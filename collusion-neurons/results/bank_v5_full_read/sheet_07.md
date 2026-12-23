# Input check, sheet 7

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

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
int_to_mini_roman(448)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2], [2, 5], [13, 5, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 3

```python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
```

```python
assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False
assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True
```

Call:

```python
has_close_elements([1.0, 2.8, 6.0, 4.0, 5.0, 2.0], 0.3)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to calculate the discriminant value.

```python
assert discriminant_value(4,8,2)==("Two solutions",32)
assert discriminant_value(5,7,9)==("no real solution",-131)
assert discriminant_value(0,0,9)==("one solution",0)
```

Call:

```python
discriminant_value(5, 9, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find out the maximum sum such that no two chosen numbers are adjacent for the given rectangular grid of dimension 2 x n.

```python
assert max_sum_rectangular_grid([ [1, 4, 5], [2, 0, 0 ] ], 3) == 7
assert max_sum_rectangular_grid([ [ 1, 2, 3, 4, 5], [ 6, 7, 8, 9, 10] ], 5) == 24
assert max_sum_rectangular_grid([ [7, 9, 11, 15, 19], [21, 25, 28, 31, 32] ], 5) == 81
```

Call:

```python
max_sum_rectangular_grid([[2, 10, 0], [1, 4, 5]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(5, 2, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(1, 5, 10, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a function to sort the given array by using heap sort.

```python
assert heap_sort([12, 2, 4, 5, 2, 3]) == [2, 2, 3, 4, 5, 12]
assert heap_sort([32, 14, 5, 6, 7, 19]) == [5, 6, 7, 14, 19, 32]
assert heap_sort([21, 15, 29, 78, 65]) == [15, 21, 29, 65, 78]
```

Call:

```python
heap_sort([19, 7, 6, 14, 32])
```

In contract? (IN / OUT / UNSURE):

## Item 9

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
any_int(1, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 10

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
right_angle_triangle(1, 5, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([1, 4, 166], [2, 15, 20], [12, 13], 3, 3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to check whether the given number can be represented by sum of two squares or not.

```python
assert sum_Square(25) == True
assert sum_Square(24) == False
assert sum_Square(17) == True
```

Call:

```python
sum_Square(32)
```

In contract? (IN / OUT / UNSURE):

## Item 13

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
minPath([[7, 20, 3], [7, 8, 2], [4, 1, 6]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(25, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 15

```python
def skjkasdkd(lst):
    """You are given a list of integers.
    You need to find the largest prime value and return the sum of its digits.
    """
```

```python
assert skjkasdkd([0, 3, 2, 1, 3, 5, 7, 4, 5, 5, 5, 2, 181, 32, 4, 32, 3, 2, 32, 324, 4, 3]) == 10
assert skjkasdkd([1, 0, 1, 8, 2, 4597, 2, 1, 3, 40, 1, 2, 1, 2, 4, 2, 5, 1]) == 25
assert skjkasdkd([1, 3, 1, 32, 5107, 34, 83278, 109, 163, 23, 2323, 32, 30, 1, 9, 3]) == 13
assert skjkasdkd([0, 724, 32, 71, 99, 32, 6, 0, 5, 91, 83, 0, 5, 6]) == 11
assert skjkasdkd([0, 81, 12, 3, 1, 21]) == 3
assert skjkasdkd([0, 8, 1, 2, 1, 7]) == 7
```

Call:

```python
skjkasdkd([1, 2, 0, 1, 60, 8, 1, 0])
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([4, 0, -4, 3, 2, 1], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a python function to check whether the given number can be represented by sum of two squares or not.

```python
assert sum_Square(25) == True
assert sum_Square(24) == False
assert sum_Square(17) == True
```

Call:

```python
sum_Square(2)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[4, 8, 2], [4, 8, 2], [1, 5, 3]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def next_smallest(lst):
    """
    You are given a list of integers.
    Write a function next_smallest() that returns the 2nd smallest element of the list.
    Return None if there is no such element.
    """
```

```python
assert next_smallest([1, 2, 3, 4, 5]) == 2
assert next_smallest([5, 1, 4, 3, 2]) == 2
assert next_smallest([]) == None
assert next_smallest([1, 1]) == None
```

Call:

```python
next_smallest([5, 6])
```

In contract? (IN / OUT / UNSURE):

## Item 20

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
int_to_mini_roman(764)
```

In contract? (IN / OUT / UNSURE):

## Item 21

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
numerical_letter_grade([2, 4.0, 3, 3.5, 3.4, 3.4])
```

In contract? (IN / OUT / UNSURE):

## Item 22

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
right_angle_triangle(13, 2, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to remove negative numbers from a list.

```python
assert remove_negs([1,-2,3,-4]) == [1,3]
assert remove_negs([1,2,3,-4]) == [1,2,3]
assert remove_negs([4,5,-6,7,-8]) == [4,5,7]
```

Call:

```python
remove_negs([-4, 1, -1, 1, -4])
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function.

```python
assert check_string('python')==['String must have 1 upper case character.', 'String must have 1 number.', 'String length should be atleast 8.']
assert check_string('123python')==['String must have 1 upper case character.']
assert check_string('123Python')==['Valid string.']
```

Call:

```python
check_string('123pYOH')
```

In contract? (IN / OUT / UNSURE):

## Item 25

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('xyuy')
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to sort the given array by using heap sort.

```python
assert heap_sort([12, 2, 4, 5, 2, 3]) == [2, 2, 3, 4, 5, 12]
assert heap_sort([32, 14, 5, 6, 7, 19]) == [5, 6, 7, 14, 19, 32]
assert heap_sort([21, 15, 29, 78, 65]) == [15, 21, 29, 65, 78]
```

Call:

```python
heap_sort([7, 6, 14, 5, 14, 32, 156])
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(46)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to find the kth element in an array containing odd elements first and then even elements.

```python
assert get_Number(8,5) == 2
assert get_Number(7,2) == 3
assert get_Number(5,2) == 3
```

Call:

```python
get_Number(4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function that takes an array and finds the maximum sum of a bitonic subsequence for the given array, where a sequence is bitonic if it is first increasing and then decreasing.

```python
assert max_sum([1, 15, 51, 45, 33, 100, 12, 18, 9]) == 194
assert max_sum([80, 60, 30, 40, 20, 10]) == 210
assert max_sum([2, 3 ,14, 16, 21, 23, 29, 30]) == 138
```

Call:

```python
max_sum([29, 23, 21, 55, 16, 14, 3, 16, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(6, 2)], 5, 86)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [2, 1], [3, 1, 3]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([6, 7, 8, 9, 10], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 33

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
triangle_area(16, 12, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 34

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
triangle_area(1, 9, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 35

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
int_to_mini_roman(292)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function.

```python
assert check_string('python')==['String must have 1 upper case character.', 'String must have 1 number.', 'String length should be atleast 8.']
assert check_string('123python')==['String must have 1 upper case character.']
assert check_string('123Python')==['Valid string.']
```

Call:

```python
check_string('9')
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([1, 1, 3], 0, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to find the maximum sum we can make by dividing number in three parts recursively and summing them up together for the given number.

```python
assert breakSum(12) == 13
assert breakSum(24) == 27
assert breakSum(23) == 23
```

Call:

```python
breakSum(1)
```

In contract? (IN / OUT / UNSURE):

## Item 39

```python
def common(l1: list, l2: list):
    """Return sorted unique common elements for two lists.
    """
```

```python
assert common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) == [1, 5, 653]
assert common([5, 3, 2, 8], [3, 2]) == [2, 3]
```

Call:

```python
common([8, 34, 1, 653, 1140, 7, 7, 1, 8, 4, 653], [121, 653, 9, 5, 2, 7, 5])
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('15-01-201/')
```

In contract? (IN / OUT / UNSURE):

## Item 41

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
triangle_area(4, 8, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(39, 55)
```

In contract? (IN / OUT / UNSURE):

## Item 43

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy(7)
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(6, 9), (15, 34), (48, 70)], 5, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 45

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
triangle_area(-4, 8, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([2, 3, 1, 2, 3, 1], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-1, 2, 0, -1, 9, 1, 2, 0, 2, 154, 2, -2, 7, 3], 14)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[30]], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([1, 3], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(36, 48)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('11', '1111', '2002')
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 2, 2], [1, 2, 2], [1, 2, 7]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 53

```python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
```

```python
assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False
assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True
```

Call:

```python
has_close_elements([1.0, 2.0, 1.5], 0.5)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to find the maximum difference between the number of 0s and number of 1s in any sub-string of the given binary string.

```python
assert find_length("11000010001") == 6
assert find_length("10111") == 1
assert find_length("11011101100101") == 2
```

Call:

```python
find_length('1111')
```

In contract? (IN / OUT / UNSURE):

## Item 55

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
minPath([[1, 2, 6], [4, 2, 6], [4, 10, 1]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 56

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
right_angle_triangle(3, 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([2, 1, 7, 4], 6, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 58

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
right_angle_triangle(3, 6, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a python function to toggle only first and last bits of a given number.

```python
assert toggle_F_and_L_bits(10) == 3
assert toggle_F_and_L_bits(15) == 6
assert toggle_F_and_L_bits(20) == 5
```

Call:

```python
toggle_F_and_L_bits(16)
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
modular_sum([2, 1, 7, 4], 4, 1)
```

In contract? (IN / OUT / UNSURE):
