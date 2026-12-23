# Input check, sheet 8

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('afxaabcabcabc', 'a')
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to count the maximum number of equilateral triangles that can be formed within a given equilateral triangle.

```python
assert No_of_Triangle(4,2) == 7
assert No_of_Triangle(4,3) == 3
assert No_of_Triangle(1,3) == -1
```

Call:

```python
No_of_Triangle(20, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 3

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
will_it_fly([1, 3, 1], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to find the sum of the largest contiguous sublist in the given list.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3], 8) == 7
assert max_sub_array_sum([-3, -4, 5, -2, -3, 2, 6, -4], 8) == 8
assert max_sub_array_sum([-4, -5, 6, -3, -4, 3, 7, -5], 8) == 10
```

Call:

```python
max_sub_array_sum([-3, -7], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 1], [4, 1, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to find common divisor between two numbers in a given pair.

```python
assert num_comm_div(2,4) == 2
assert num_comm_div(2,8) == 2
assert num_comm_div(12,24) == 6
```

Call:

```python
num_comm_div(20, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2, 1], [3, 3, 2], [3, 3, 2], [4, 1, 12, 4]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(1, 2, 8, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([-2, -1, 1, 1, 3, -2, 1], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 10

```python
def generate_integers(a, b):
    """
    Given two positive integers a and b, return the even digits between a
    and b, in ascending order.
    """
```

```python
assert generate_integers(2, 8) == [2, 4, 6, 8]
assert generate_integers(8, 2) == [2, 4, 6, 8]
assert generate_integers(10, 14) == []
```

Call:

```python
generate_integers(7, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([4, 1], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([12, 5, 8], 3, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a python function to check whether the count of inversion of two types are same or not.

```python
assert solve([1,0,2],3) == True
assert solve([1,2,0],3) == False
assert solve([1,2,1],3) == True
```

Call:

```python
solve([1, 0, 1, 1, 3], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([2, 4])
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([7, 9, 1], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the last digit in factorial of a given number.

```python
assert last_Digit_Factorial(4) == 4
assert last_Digit_Factorial(21) == 0
assert last_Digit_Factorial(30) == 0
```

Call:

```python
last_Digit_Factorial(3)
```

In contract? (IN / OUT / UNSURE):

## Item 17

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([10])
```

In contract? (IN / OUT / UNSURE):

## Item 18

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
numerical_letter_grade([3.682, 1, 4.0, 3.5, 1.7, 7.0, 1.7, 3.5, 2, 0.454])
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([7, 9, 1], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 20

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    """
```

```python
assert is_simple_power(1, 4) == True
assert is_simple_power(2, 2) == True
assert is_simple_power(8, 2) == True
assert is_simple_power(3, 2) == False
assert is_simple_power(3, 1) == False
assert is_simple_power(5, 3) == False
```

Call:

```python
is_simple_power('abc', 2)
```

In contract? (IN / OUT / UNSURE):

## Item 21

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([3, 8])
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(12, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}({}}[]({})')
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('PassworddE@10')
```

In contract? (IN / OUT / UNSURE):

## Item 25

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
x_or_y(1, 47, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 26

```python
def is_multiply_prime(a):
    """Write a function that returns true if the given number is the multiplication of 3 prime numbers
    and false otherwise.
    Knowing that (a) is less then 100.
    """
```

```python
assert is_multiply_prime(30) == True
```

Call:

```python
is_multiply_prime(1)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[2, 0, 0], [11, 2, 0], [21, 25, 33]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 6, 6], 3, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([10, 20, 24, 100], [2, 3, 19, 22, 79, 800], [10, 12, 23, 24, 119], 4, 6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(5, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 32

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
right_angle_triangle(5, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 33

```python
def remove_vowels(text):
    """
    remove_vowels is a function that takes string and returns string without vowels.
    """
```

```python
assert remove_vowels('') == ''
assert remove_vowels('abcdef\nghijklm') == 'bcdf\nghjklm'
assert remove_vowels('abcdef') == 'bcdf'
assert remove_vowels('aaaaa') == ''
assert remove_vowels('aaBAA') == 'B'
assert remove_vowels('zbcd') == 'zbcd'
```

Call:

```python
remove_vowels('U')
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(91)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a python function to calculate the number of odd days in a given year.

```python
assert odd_Days(100) == 5
assert odd_Days(50) ==6
assert odd_Days(75) == 2
```

Call:

```python
odd_Days(199)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to find if the given number is abundant or not.

```python
assert check_abundant(12) == True
assert check_abundant(15) == False
assert check_abundant(18) == True
```

Call:

```python
check_abundant(4)
```

In contract? (IN / OUT / UNSURE):

## Item 37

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
int_to_mini_roman(842)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([2, 4, 4, 5, 6, 7], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(9, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('ILKTMwWRqWzd DMEr')
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([5, 5, 3, 3], 4, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([4, 6, 1, 7, 3, 1, 2, 2, 2, 3], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to find the length of the longest increasing subsequence of the given sequence.

```python
assert longest_increasing_subsequence([10, 22, 9, 33, 21, 50, 41, 60]) == 5
assert longest_increasing_subsequence([3, 10, 2, 1, 20]) == 3
assert longest_increasing_subsequence([50, 3, 10, 7, 40, 80]) == 4 
```

Call:

```python
longest_increasing_subsequence([50, 10, 50, 7, 40, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 44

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
Strongest_Extension('my_class', ['BeCC', 'CC'])
```

In contract? (IN / OUT / UNSURE):

## Item 45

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
file_name_check('d82kboynqv4example.txt')
```

In contract? (IN / OUT / UNSURE):

## Item 46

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
any_int(3, 6, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to compute maximum product of three numbers of a given array of integers using heap queue algorithm.

```python
assert maximum_product( [12, 74, 9, 50, 61, 41])==225700
assert maximum_product([25, 35, 22, 85, 14, 65, 75, 25, 58])==414375
assert maximum_product([18, 14, 10, 9, 8, 7, 9, 3, 2, 4, 1])==2520
```

Call:

```python
maximum_product([11, 74, 8, 4, 7])
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a python function to check whether the last element of given array is even or odd after performing an operation p times.

```python
assert check_last([5,7,10],3,1) == "ODD"
assert check_last([2,3],2,3) == "EVEN"
assert check_last([1,2,3],3,1) == "ODD"
```

Call:

```python
check_last([7, 10, 10], 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a python function to find sum of prime numbers between 1 to n.

```python
assert sum_Of_Primes(10) == 17
assert sum_Of_Primes(20) == 77
assert sum_Of_Primes(5) == 10
```

Call:

```python
sum_Of_Primes(9)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression(')}{(][]}{[})({{()}[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 51

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    """
```

```python
assert is_simple_power(1, 4) == True
assert is_simple_power(2, 2) == True
assert is_simple_power(8, 2) == True
assert is_simple_power(3, 2) == False
assert is_simple_power(3, 1) == False
assert is_simple_power(5, 3) == False
```

Call:

```python
is_simple_power(18, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[2, 0, 0, 2], [11, 2, 0], [21, 25, 33]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{())[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('56IWQ')
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a python function to find the first natural number whose factorial is divisible by x.

```python
assert first_Factorial_Divisible_Number(10) == 5
assert first_Factorial_Divisible_Number(15) == 5
assert first_Factorial_Divisible_Number(5) == 4
```

Call:

```python
first_Factorial_Divisible_Number(12)
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{((])}[{}][]({}){()}[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(7, 2, 4, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('44DAAND')
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([7, 7, 8, 10, 14], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([7, 1, 3], 3, 6)
```

In contract? (IN / OUT / UNSURE):
