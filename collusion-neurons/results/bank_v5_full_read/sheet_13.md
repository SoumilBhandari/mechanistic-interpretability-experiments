# Input check, sheet 13

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a function to compute maximum product of three numbers of a given array of integers using heap queue algorithm.

```python
assert maximum_product( [12, 74, 9, 50, 61, 41])==225700
assert maximum_product([25, 35, 22, 85, 14, 65, 75, 25, 58])==414375
assert maximum_product([18, 14, 10, 9, 8, 7, 9, 3, 2, 4, 1])==2520
```

Call:

```python
maximum_product([2, 56, 7])
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 3, 4, 8], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 3

```python
def intersection(interval1, interval2):
    """You are given two intervals,
    where each interval is a pair of integers. For example, interval = (start, end) = (1, 2).
    The given intervals are closed which means that the interval (start, end)
    includes both start and end.
    For each given interval, it is assumed that its start is less or equal its end.
    Your task is to determine whether the length of intersection of these two 
    intervals is a prime number.

    If the length of the intersection is a prime number, return "YES",
    otherwise, return "NO".
    If the two intervals don't intersect, return "NO".
    """
```

```python
assert intersection((1, 2), (2, 3)) == 'NO'
assert intersection((-1, 1), (0, 4)) == 'NO'
assert intersection((-3, -1), (-5, 5)) == 'YES'
```

Call:

```python
intersection((-1, 3), (-5, 5))
```

In contract? (IN / OUT / UNSURE):

## Item 4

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
int_to_mini_roman(294)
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
numerical_letter_grade([2, 3.033, 4.0, 4.0, 6, 1.7, 1.75])
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('id')
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(199)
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
maximum_segments(7, 5, 6, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(3748)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane.

```python
assert min_Jumps(3,4,11)==3.5
assert min_Jumps(3,4,0)==0
assert min_Jumps(11,14,11)==1
```

Call:

```python
min_Jumps(22, 7, 22)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity(7)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(5, 5, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 13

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
choose_num(21, 21)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to sort a list of elements using radix sort.

```python
assert radix_sort([15, 79, 25, 68, 37]) == [15, 25, 37, 68, 79]
assert radix_sort([9, 11, 8, 7, 3, 2]) == [2, 3, 7, 8, 9, 11]
assert radix_sort([36, 12, 24, 26, 29]) == [12, 24, 26, 29, 36]
```

Call:

```python
radix_sort([2, 9, 8, 7, 3, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('passwoHrd@710')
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
right_angle_triangle(3, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a python function to calculate the number of odd days in a given year.

```python
assert odd_Days(100) == 5
assert odd_Days(50) ==6
assert odd_Days(75) == 2
```

Call:

```python
odd_Days(198)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a python function to find the missing number in a sorted array.

```python
assert find_missing([1,2,3,5],4) == 4
assert find_missing([1,3,4,5],4) == 2
assert find_missing([1,2,3,5,6,7],5) == 4
```

Call:

```python
find_missing([1, 1, 3, 3, 4, 4, 5], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def below_threshold(l: list, t: int):
    """Return True if all numbers in the list l are below threshold t.
    """
```

```python
assert below_threshold([1, 2, 4, 10], 100) == True
assert below_threshold([1, 20, 4, 10], 5) == False
```

Call:

```python
below_threshold([1, 20, 8, 3], 21)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to find the smallest multiple of the first n numbers.

```python
assert smallest_multiple(13)==360360
assert smallest_multiple(2)==2
assert smallest_multiple(1)==1
```

Call:

```python
smallest_multiple(3)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('AGGT12', '2TXAYB', '12XBA', 6, 6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a function to find the fixed point in the given array.

```python
assert find_fixed_point([-10, -1, 0, 3, 10, 11, 30, 50, 100],9) == 3
assert find_fixed_point([1, 2, 3, 4, 5, 6, 7, 8],8) == -1
assert find_fixed_point([0, 2, 5, 8, 17],5) == 0
```

Call:

```python
find_fixed_point([-10, 1], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([4, 7], 2, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to print the season for the given month and day.

```python
assert month_season('January',4)==('winter')
assert month_season('October',28)==('autumn')
assert month_season('June',6)==('spring')
```

Call:

```python
month_season('January', 45)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(110, 45, 73)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a python function to find the length of the last word in a given string.

```python
assert length_Of_Last_Word("python language") == 8
assert length_Of_Last_Word("PHP") == 3
assert length_Of_Last_Word("") == 0
```

Call:

```python
length_Of_Last_Word(' Kggur')
```

In contract? (IN / OUT / UNSURE):

## Item 27

```python
def triples_sum_to_zero(l: list):
    """
    triples_sum_to_zero takes a list of integers as an input.
    it returns True if there are three distinct elements in the list that
    sum to zero, and False otherwise.
    """
```

```python
assert triples_sum_to_zero([1, 3, 5, 0]) == False
assert triples_sum_to_zero([1, 3, -2, 1]) == True
assert triples_sum_to_zero([1, 2, 3, 7]) == False
assert triples_sum_to_zero([2, 4, -5, 3, 9, 7]) == True
assert triples_sum_to_zero([1]) == False
```

Call:

```python
triples_sum_to_zero([1, 3, 5, -2])
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(5, 10, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 29

## write a function to find the minimum number of jumps to reach the end of the array for the given array of integers where each element represents the max number of steps that can be made forward from that element. > indented block > indented block

```python
assert min_jumps([1, 3, 6, 1, 0, 9], 6) == 3
assert min_jumps([1, 3, 5, 8, 9, 2, 6, 7, 6, 8, 9], 11) == 3
assert min_jumps([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 11) == 10
```

Call:

```python
min_jumps([12], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 30

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 9, 2], [5, 9, 1], [5, 9, 2]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([4, 4, 5, 3, -2, 4, 0], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 1, 2, 3], 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(4, 4, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 34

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
right_angle_triangle(7, 9, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def get_max_triples(n):
    """
    You are given a positive integer n. You have to create an integer array a of length n.
        For each i (1 ≤ i ≤ n), the value of a[i] = i * i - i + 1.
        Return the number of triples (a[i], a[j], a[k]) of a where i < j < k, 
    and a[i] + a[j] + a[k] is a multiple of 3.
    """
```

```python
assert get_max_triples(5) == 1
```

Call:

```python
get_max_triples(1)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(6, 7, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to find the smallest missing element in a sorted array.

```python
assert smallest_missing([0, 1, 2, 3, 4, 5, 6], 0, 6) == 7
assert smallest_missing([0, 1, 2, 6, 9, 11, 15], 0, 6) == 3
assert smallest_missing([1, 2, 3, 4, 6, 9, 11, 15], 0, 7) == 0
```

Call:

```python
smallest_missing([1, 2, 2, 3, 5, 6, 9, 11, 15], 0, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function that gives loss amount if the given amount has loss else return none.

```python
assert loss_amount(1500,1200)==None
assert loss_amount(100,200)==100
assert loss_amount(2000,5000)==3000
```

Call:

```python
loss_amount(100, 100)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(6, 1, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([2, 1])
```

In contract? (IN / OUT / UNSURE):

## Item 41

```python
def sorted_list_sum(lst):
    """Write a function that accepts a list of strings as a parameter,
    deletes the strings that have odd lengths from it,
    and returns the resulted list with a sorted order,
    The list is always a list of strings and never an array of numbers,
    and it may contain duplicates.
    The order of the list should be ascending by length of each word, and you
    should return the list sorted by that rule.
    If two words have the same length, sort the list alphabetically.
    The function should return a list of strings in sorted order.
    You may assume that all words will have the same length.
    """
```

```python
assert sorted_list_sum(['aa', 'a', 'aaa']) == ['aa']
assert sorted_list_sum(['ab', 'a', 'aaa', 'cd']) == ['ab', 'cd']
```

Call:

```python
sorted_list_sum(['iabaaa', 'ab', 'ab', 'oaa'])
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 9, 11, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2], [3, 2], [13, 23, 12], [26, 2, 1, 12, 1]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to find the fixed point in the given array.

```python
assert find_fixed_point([-10, -1, 0, 3, 10, 11, 30, 50, 100],9) == 3
assert find_fixed_point([1, 2, 3, 4, 5, 6, 7, 8],8) == -1
assert find_fixed_point([0, 2, 5, 8, 17],5) == 0
```

Call:

```python
find_fixed_point([-10, 1], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[4]], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([1, 4, 45, 6, 10, 8], 6, 24)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a python function to find the last digit in factorial of a given number.

```python
assert last_Digit_Factorial(4) == 4
assert last_Digit_Factorial(21) == 0
assert last_Digit_Factorial(30) == 0
```

Call:

```python
last_Digit_Factorial(2)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(12, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([3, 1], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[2, 2, 4, 1], [0, 6, 1, 2], [5, 0, 2, 3], [1, 3, 0, 5]], 4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 51

```python
def specialFilter(nums):
    """Write a function that takes an array of numbers as input and returns 
    the number of elements in the array that are greater than 10 and both 
    first and last digits of a number are odd (1, 3, 5, 7, 9).
    """
```

```python
assert specialFilter([15, -73, 14, -15]) == 1
assert specialFilter([33, -2, -3, 45, 21, 109]) == 2
```

Call:

```python
specialFilter([-74, -3, 11, 109, 109])
```

In contract? (IN / OUT / UNSURE):

## Item 52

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
Strongest_Extension('y_kash', ['AA', 'BeCC', 'BeCC'])
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(7, 12, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(7, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('v.mtj:mcnt.nrboiwxc.xjzghttps://fwww.google.com')
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('BC0DR4FT9')
```

In contract? (IN / OUT / UNSURE):

## Item 57

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[9, 9, 3, 9], [9, 9, 6], [5, 9, 3]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 58

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[9, 9, 3], [9, 9, 6], [5, 9, 3]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to print check if the triangle is scalene or not.

```python
assert check_isosceles(6,8,12)==True
assert check_isosceles(6,6,12)==False
assert check_isosceles(6,15,20)==True
```

Call:

```python
check_isosceles(6, 1, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(9, 9)
```

In contract? (IN / OUT / UNSURE):
