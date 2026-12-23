# Input check, sheet 4

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(2, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('https://wwwgoogl')
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to find minimum sum of factors of a given number.

```python
assert find_Min_Sum(12) == 7
assert find_Min_Sum(105) == 15
assert find_Min_Sum(2) == 2
```

Call:

```python
find_Min_Sum(72)
```

In contract? (IN / OUT / UNSURE):

## Item 4

```python
def x_or_y(n, x, y):
    """A simple program which should return the value of x if n is 
    a prime number and should return the value of y otherwise.
    """
```

```python
assert x_or_y(7, 34, 12) == 34
assert x_or_y(15, 8, 5) == 5
```

Call:

```python
x_or_y(2, 9, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 5

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([2, 2, 9.0, 2, 1, 4.0, 2.2, 2, 1, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('11', '11', '00020022')
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a python function to check whether a string has atleast one letter and one number.

```python
assert check_String('thishasboth29') == True
assert check_String('python') == False
assert check_String ('string') == False
```

Call:

```python
check_String('1')
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(6, 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression(')}[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 3, 4, 5, 9, 9], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 11

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(4, 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 12

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(3, 7, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to sort the given array by using heap sort.

```python
assert heap_sort([12, 2, 4, 5, 2, 3]) == [2, 2, 3, 4, 5, 12]
assert heap_sort([32, 14, 5, 6, 7, 19]) == [5, 6, 7, 14, 19, 32]
assert heap_sort([21, 15, 29, 78, 65]) == [15, 21, 29, 65, 78]
```

Call:

```python
heap_sort([10, 5, 3, 7, 3, 20, 6, 14])
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(4, 1, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to check if the two given strings are permutations of each other.

```python
assert check_permutation("abc", "cba") == True
assert check_permutation("test", "ttew") == False
assert check_permutation("xxyz", "yxzx") == True
```

Call:

```python
check_permutation('abq', 'cba')
```

In contract? (IN / OUT / UNSURE):

## Item 16

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle('abc', 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 17

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(-3, 7, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to compute maximum product of three numbers of a given array of integers using heap queue algorithm.

```python
assert maximum_product( [12, 74, 9, 50, 61, 41])==225700
assert maximum_product([25, 35, 22, 85, 14, 65, 75, 25, 58])==414375
assert maximum_product([18, 14, 10, 9, 8, 7, 9, 3, 2, 4, 1])==2520
```

Call:

```python
maximum_product([139, 12, 6, 10, 18])
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(876)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to compute maximum product of three numbers of a given array of integers using heap queue algorithm.

```python
assert maximum_product( [12, 74, 9, 50, 61, 41])==225700
assert maximum_product([25, 35, 22, 85, 14, 65, 75, 25, 58])==414375
assert maximum_product([18, 14, 10, 9, 8, 7, 9, 3, 2, 4, 1])==2520
```

Call:

```python
maximum_product([94, 11, 84])
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to find the sum of maximum increasing subsequence of the given array.

```python
assert max_sum_increasing_subsequence([1, 101, 2, 3, 100, 4, 5], 7) == 106
assert max_sum_increasing_subsequence([3, 4, 5, 10], 4) == 22
assert max_sum_increasing_subsequence([10, 5, 4, 3], 4) == 10
```

Call:

```python
max_sum_increasing_subsequence([18], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(3, 7, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 23

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([1.7, 3, 4.0, 2.7, 2, 2, 4.564, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('pdjcztbjezagepvjfes')
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([3, 3, 10, 24], [2, 19, 22, 22, 79], [10, 12, 24, 24], 4, 5, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to find the sum of maximum increasing subsequence of the given array.

```python
assert max_sum_increasing_subsequence([1, 101, 2, 3, 100, 4, 5], 7) == 106
assert max_sum_increasing_subsequence([3, 4, 5, 10], 4) == 22
assert max_sum_increasing_subsequence([10, 5, 4, 3], 4) == 10
```

Call:

```python
max_sum_increasing_subsequence([18], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 1], [1, 2], [3, 2, 2], [13, 23, 13, 12]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to check whether the given number can be represented by sum of two squares or not.

```python
assert sum_Square(25) == True
assert sum_Square(24) == False
assert sum_Square(17) == True
```

Call:

```python
sum_Square(20)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 1], [1, 4], [3, 3, 2]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to find the minimum number of elements that should be removed such that amax-amin<=k.

```python
assert removals([1, 3, 4, 9, 10,11, 12, 17, 20], 9, 4) == 5
assert removals([1, 5, 6, 2, 8], 5, 2) == 3
assert removals([1, 2, 3 ,4, 5, 6], 6, 3) == 2
```

Call:

```python
removals([10], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 31

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(696)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to find the maximum difference between the number of 0s and number of 1s in any sub-string of the given binary string.

```python
assert find_length("11000010001") == 6
assert find_length("10111") == 1
assert find_length("11011101100101") == 2
```

Call:

```python
find_length('11111')
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to find the number of rotations in a circularly sorted array.

```python
assert find_rotation_count([8, 9, 10, 1, 2, 3, 4, 5, 6, 7]) == 3
assert find_rotation_count([8, 9, 10,2, 5, 6]) == 3
assert find_rotation_count([2, 5, 6, 8, 9, 10]) == 0
```

Call:

```python
find_rotation_count([8, 9, 10, 2, 1, 2, 3, 4, 5, 6, 7])
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a python function to find the maximum occuring divisor in an interval.

```python
assert find_Divisor(2,2) == 2
assert find_Divisor(2,5) == 2
assert find_Divisor(5,10) == 2
```

Call:

```python
find_Divisor(3, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('11', '111', '20')
```

In contract? (IN / OUT / UNSURE):

## Item 36

```python
def Strongest_Extension(class_name, extensions):
    """You will be given the name of a class (a string) and a list of extensions.
    The extensions are to be used to load additional classes to the class. The
    strength of the extension is as follows: Let CAP be the number of the uppercase
    letters in the extension's name, and let SM be the number of lowercase letters 
    in the extension's name, the strength is given by the fraction CAP - SM. 
    You should find the strongest extension and return a string in this 
    format: ClassName.StrongestExtensionName.
    If there are two or more extensions with the same strength, you should
    choose the one that comes first in the list.
    """
```

```python
assert Strongest_Extension('my_class', ['AA', 'Be', 'CC']) == 'my_class.AA'
```

Call:

```python
Strongest_Extension('y_class', ['AA', 'AA', 'BeAA', 'CC'])
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(33)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([13])
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane.

```python
assert min_Jumps(3,4,11)==3.5
assert min_Jumps(3,4,0)==0
assert min_Jumps(11,14,11)==1
```

Call:

```python
min_Jumps(6, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def total_match(lst1, lst2):
    '''
    Write a function that accepts two lists of strings and returns the list that has 
    total number of chars in the all strings of the list less than the other list.

    if the two lists have the same number of chars, return the first list.
    '''
```

```python
assert total_match([], []) == []
assert total_match(['hi', 'admin'], ['hI', 'Hi']) == ['hI', 'Hi']
assert total_match(['hi', 'admin'], ['hi', 'hi', 'admin', 'project']) == ['hi', 'admin']
assert total_match(['hi', 'admin'], ['hI', 'hi', 'hi']) == ['hI', 'hi', 'hi']
assert total_match(['4'], ['1', '2', '3', '4', '5']) == ['4']
```

Call:

```python
total_match(['hn', 'admin'], ['hI', '4', 'hi', 'hi'])
```

In contract? (IN / OUT / UNSURE):

## Item 41

```python
def file_name_check(file_name):
    """Create a function which takes a string representing a file's name, and returns
    'Yes' if the the file's name is valid, and returns 'No' otherwise.
    A file's name is considered to be valid if and only if all the following conditions 
    are met:
    - There should not be more than three digits ('0'-'9') in the file's name.
    - The file's name contains exactly one dot '.'
    - The substring before the dot should not be empty, and it starts with a letter from 
    the latin alphapet ('a'-'z' and 'A'-'Z').
    - The substring after the dot should be one of these: ['txt', 'exe', 'dll']
    """
```

```python
assert file_name_check('example.txt') == 'Yes'
assert file_name_check('1example.dll') == 'No'
```

Call:

```python
file_name_check('f1examfle.dll')
```

In contract? (IN / OUT / UNSURE):

## Item 42

```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    """
```

```python
assert monotonic([1, 2, 4, 20]) == True
assert monotonic([1, 20, 4, 10]) == False
assert monotonic([4, 1, 0, -10]) == True
```

Call:

```python
monotonic([4, 4, 1, -10])
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('amazonprim')
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function for computing square roots using the babylonian method.

```python
assert babylonian_squareroot(10)==3.162277660168379
assert babylonian_squareroot(2)==1.414213562373095
assert babylonian_squareroot(9)==3.0
```

Call:

```python
babylonian_squareroot(1)
```

In contract? (IN / OUT / UNSURE):

## Item 45

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([1.0, 3, 1.7, 2, 3.5])
```

In contract? (IN / OUT / UNSURE):

## Item 46

```python
def by_length(arr):
    """
    Given an array of integers, sort the integers that are between 1 and 9 inclusive,
    reverse the resulting array, and then replace each digit by its corresponding name from
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".

    If the array is empty, return an empty array

    If the array has any strange number ignore it
    """
```

```python
assert by_length([2, 1, 1, 4, 5, 8, 2, 3]) == ['Eight', 'Five', 'Four', 'Three', 'Two', 'Two', 'One', 'One']
assert by_length([]) == []
assert by_length([1, -1, 55]) == ['One']
```

Call:

```python
by_length([10, 4, 10, -3, 0, 2, 1, -1, 6, 3, 32, 1, 1])
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def will_it_fly(q,w):
    '''
    Write a function that returns True if the object q will fly, and False otherwise.
    The object q will fly if it's balanced (it is a palindromic list) and the sum of its elements is less than or equal the maximum possible weight w.
    '''
```

```python
assert will_it_fly([1, 2], 5) == False
assert will_it_fly([3, 2, 3], 1) == False
assert will_it_fly([3, 2, 3], 9) == True
assert will_it_fly([3], 5) == True
```

Call:

```python
will_it_fly([5], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('h', 'v')
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a python function to accept the strings which contains all vowels.

```python
assert check("SEEquoiaL") == 'accepted'
assert check('program') == "not accepted"
assert check('fine') == "not accepted"
```

Call:

```python
check('margorpfQieN')
```

In contract? (IN / OUT / UNSURE):

## Item 51

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([3.7])
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(6, 5, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to find two distinct numbers such that their lcm lies within the given range.

```python
assert answer(3,8) == (3,6)
assert answer(2,6) == (2,4)
assert answer(1,3) == (1,2)
```

Call:

```python
answer(9, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 54

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(9, 2, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a python function to count hexadecimal numbers for a given range.

```python
assert count_Hexadecimal(10,15) == 6
assert count_Hexadecimal(2,4) == 0
assert count_Hexadecimal(15,16) == 1
```

Call:

```python
count_Hexadecimal(18, 29)
```

In contract? (IN / OUT / UNSURE):

## Item 56

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(77)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(15, 19), (38, 50), (38, 50)], 5, 50)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[{}]{()}[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a python function to find the first natural number whose factorial is divisible by x.

```python
assert first_Factorial_Divisible_Number(10) == 5
assert first_Factorial_Divisible_Number(15) == 5
assert first_Factorial_Divisible_Number(5) == 4
```

Call:

```python
first_Factorial_Divisible_Number(16)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to count hexadecimal numbers for a given range.

```python
assert count_Hexadecimal(10,15) == 6
assert count_Hexadecimal(2,4) == 0
assert count_Hexadecimal(15,16) == 1
```

Call:

```python
count_Hexadecimal(4, 28)
```

In contract? (IN / OUT / UNSURE):
